import { describe, expect, it, vi } from 'vitest'
import { MarketplaceApiError } from '../lib/api'
import type { MarketplaceServiceRequest, NewServiceRequest } from '../lib/types'
import {
  classifyCreateFailure,
  persistResolution,
  resolveOrphanedSubmission,
  resolvePendingSubmission,
  submitAction,
} from './pendingSubmission'
import type { PendingState, Resolution, SubmissionApi } from './pendingSubmission'
import { PENDING_SUBMISSION_KEY, readPendingSubmission, RECOVERY_KEY, writePendingSubmission } from './requestRecovery'
import type { PendingSubmission, RecoveryStorage } from './requestRecovery'

const KEY = '3f1c2b9a-7d4e-4a1b-9c3d-2e5f6a7b8c9d'
const CUSTOMER = 'a1b2c3d4-e5f6-4789-8abc-def012345678'
const REQUEST_ID = '0f0e0d0c-0b0a-4908-8706-050403020100'

const RECORD: PendingSubmission = {
  version: 1,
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

/** A Map-backed Storage stub logging every call; `failSet` keys refuse writes. */
function stubStorage(initial: Record<string, string> = {}, failSet: string[] = []) {
  const items = new Map(Object.entries(initial))
  const log: string[] = []
  const storage: RecoveryStorage = {
    getItem: (key) => items.get(key) ?? null,
    setItem: (key, value) => {
      log.push(`set ${key}`)
      if (failSet.includes(key)) throw new Error('QuotaExceededError')
      items.set(key, value)
    },
    removeItem: (key) => {
      log.push(`remove ${key}`)
      items.delete(key)
    },
  }
  return { storage, items, log }
}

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

  it('a request owned by another customer is not adopted', async () => {
    const api = scriptedApi([serviceRequest({ customerId: 'ffffffff-ffff-4fff-8fff-ffffffffffff' })], [])
    expect(await resolvePendingSubmission(RECORD, api, signal(), { lookupFirst: true })).toMatchObject({ kind: 'unresolved', reason: 'inconsistent' })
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
    expect(await resolveOrphanedSubmission({ idempotencyKey: KEY, customerId: null }, api, signal())).toMatchObject({ kind: 'adopted', via: 'lookup' })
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

describe('persistResolution', () => {
  const adopted: Resolution = { kind: 'adopted', request: serviceRequest(), via: 'retried', payloadMismatch: false }

  it('writes the recovery record before removing the pending record', () => {
    const { storage, items, log } = stubStorage({ [PENDING_SUBMISSION_KEY]: JSON.stringify(RECORD) })
    expect(persistResolution(adopted, storage)).toEqual({ recoveryWritten: true, pendingCleared: true })
    expect(log).toEqual([`set ${RECOVERY_KEY}`, `remove ${PENDING_SUBMISSION_KEY}`])
    expect(JSON.parse(items.get(RECOVERY_KEY)!)).toEqual({ version: 1, customerId: CUSTOMER, serviceRequestId: REQUEST_ID })
    expect(items.has(PENDING_SUBMISSION_KEY)).toBe(false)
  })

  it('keeps the pending record if the recovery record cannot be written', () => {
    const { storage, items, log } = stubStorage({ [PENDING_SUBMISSION_KEY]: JSON.stringify(RECORD) }, [RECOVERY_KEY])
    expect(persistResolution(adopted, storage)).toEqual({ recoveryWritten: false, pendingCleared: false })
    expect(log).toEqual([`set ${RECOVERY_KEY}`])
    expect(items.get(PENDING_SUBMISSION_KEY)).toBe(JSON.stringify(RECORD))
  })

  it('removes the pending record after a definite rejection', () => {
    const { storage, items } = stubStorage({ [PENDING_SUBMISSION_KEY]: JSON.stringify(RECORD) })
    persistResolution({ kind: 'rejected', error: new MarketplaceApiError('x', 400, 'invalid_field') }, storage)
    expect(items.has(PENDING_SUBMISSION_KEY)).toBe(false)
    expect(items.has(RECOVERY_KEY)).toBe(false)
  })

  it('touches nothing while unresolved', () => {
    const { storage, log } = stubStorage({ [PENDING_SUBMISSION_KEY]: JSON.stringify(RECORD) })
    persistResolution({ kind: 'unresolved', reason: 'ambiguous', error: offline() }, storage)
    expect(log).toEqual([])
  })
})

describe('submitAction — when a new key may be made', () => {
  const record: PendingState = { kind: 'record', record: RECORD, persisted: true }

  it('only with nothing pending', () => {
    expect(submitAction(null)).toBe('new-submission')
    expect(submitAction(record)).toBe('resolve-pending')
    expect(submitAction({ ...record, persisted: false })).toBe('resolve-pending')
    expect(submitAction({ kind: 'orphaned', idempotencyKey: KEY, customerId: null })).toBe('check-orphan')
  })
})

describe('the protocol across reloads', () => {
  /** One page load: read this tab's storage, resolve what is pending, persist the outcome. */
  async function pageLoad(storage: RecoveryStorage, api: SubmissionApi) {
    const read = readPendingSubmission(storage)
    if (read.kind !== 'record') throw new Error(`expected a pending record, got ${read.kind}`)
    expect(submitAction({ kind: 'record', record: read.record, persisted: true })).toBe('resolve-pending')
    const resolution = await resolvePendingSubmission(read.record, api, signal(), { lookupFirst: true })
    persistResolution(resolution, storage)
    return resolution
  }

  it('reload → lookup 404 → same-key POST → adopted, recovery written, pending removed', async () => {
    const { storage, items, log } = stubStorage()
    expect(writePendingSubmission(RECORD, storage)).toBe(true) // written before the original POST
    const api = scriptedApi([notFound()], [serviceRequest()])

    expect(await pageLoad(storage, api)).toMatchObject({ kind: 'adopted', via: 'retried' })
    expect(api.create).toHaveBeenCalledWith(SENT, KEY, expect.anything())
    expect(log.slice(-2)).toEqual([`set ${RECOVERY_KEY}`, `remove ${PENDING_SUBMISSION_KEY}`])
    expect(items.has(PENDING_SUBMISSION_KEY)).toBe(false)
  })

  it('repeated ambiguous failures keep the same key and payload — no fresh key', async () => {
    const { storage, items } = stubStorage()
    writePendingSubmission(RECORD, storage)
    const stored = items.get(PENDING_SUBMISSION_KEY)
    const api = scriptedApi(
      [notFound(), offline(), notFound(), notFound(), serviceRequest()],
      [serverError(), new MarketplaceApiError('x', 502, null), offline()],
    )

    for (let attempt = 0; attempt < 4; attempt++) {
      expect(await pageLoad(storage, api)).toMatchObject({ kind: 'unresolved', reason: 'ambiguous' })
      expect(items.get(PENDING_SUBMISSION_KEY)).toBe(stored) // byte-identical
      expect(items.has(RECOVERY_KEY)).toBe(false)
    }
    // Every POST carried the one key and the one stored payload.
    expect(api.create).toHaveBeenCalledTimes(3)
    for (const [input, key] of api.create.mock.calls) {
      expect(input).toEqual(SENT)
      expect(key).toBe(KEY)
    }

    // The original finally committed; the next load finds it by key.
    expect(await pageLoad(storage, api)).toMatchObject({ kind: 'adopted', via: 'lookup' })
    expect(api.create).toHaveBeenCalledTimes(3)
    expect(items.has(PENDING_SUBMISSION_KEY)).toBe(false)
  })

  it('a description that is not valid Unicode text ends in a definite rejection, not a permanently ambiguous retry', async () => {
    // An unpaired surrogate: the backend now rejects it in validation (400
    // invalid_field, nothing written) instead of failing the insert with a 500.
    const record: PendingSubmission = { ...RECORD, request: { ...RECORD.request, description: 'Kitchen tap \ud800 is leaking' } }
    const { storage, items } = stubStorage()
    expect(writePendingSubmission(record, storage)).toBe(true)
    const error = new MarketplaceApiError('description contains characters that are not valid Unicode text', 400, 'invalid_field')
    const api = scriptedApi([notFound()], [error])

    const read = readPendingSubmission(storage)
    if (read.kind !== 'record') throw new Error(`expected a pending record, got ${read.kind}`)
    const resolution = await resolvePendingSubmission(read.record, api, signal(), { lookupFirst: true })
    persistResolution(resolution, storage)

    expect(resolution).toEqual({ kind: 'rejected', error })
    expect(api.create).toHaveBeenCalledTimes(1)
    expect(api.create.mock.calls[0][1]).toBe(KEY)
    expect(items.has(PENDING_SUBMISSION_KEY)).toBe(false)
    expect(submitAction(null)).toBe('new-submission') // the tab is no longer blocked
  })

  it('a form edit while unresolved does not change what is sent', async () => {
    // The form now says something else; the pending record is what goes out.
    const edited = { ...SENT, description: 'Bathroom tap is leaking', budget: 900 }
    const { storage } = stubStorage()
    writePendingSubmission(RECORD, storage)
    const api = scriptedApi([notFound()], [serviceRequest()])
    await pageLoad(storage, api)
    expect(api.create.mock.calls[0][0]).toEqual(SENT)
    expect(api.create.mock.calls[0][0]).not.toEqual(edited)
  })

  it('a malformed record with a usable key blocks new submissions and survives a 404', async () => {
    const raw = JSON.stringify({ ...RECORD, request: { description: '' } })
    const { storage, items } = stubStorage({ [PENDING_SUBMISSION_KEY]: raw })
    const read = readPendingSubmission(storage)
    expect(read).toEqual({ kind: 'orphaned', idempotencyKey: KEY, customerId: CUSTOMER })
    if (read.kind !== 'orphaned') return
    const pending: PendingState = { kind: 'orphaned', idempotencyKey: read.idempotencyKey, customerId: read.customerId }
    expect(submitAction(pending)).toBe('check-orphan')

    const api = scriptedApi([notFound(), serviceRequest()], [])
    const first = await resolveOrphanedSubmission(pending, api, signal())
    persistResolution(first, storage)
    expect(first).toMatchObject({ kind: 'unresolved', reason: 'orphaned' })
    expect(items.get(PENDING_SUBMISSION_KEY)).toBe(raw) // not silently cleared
    expect(submitAction(pending)).toBe('check-orphan') // still blocked

    // The delayed original arrives; checking again adopts it.
    const second = await resolveOrphanedSubmission(pending, api, signal())
    persistResolution(second, storage)
    expect(second).toMatchObject({ kind: 'adopted' })
    expect(items.has(PENDING_SUBMISSION_KEY)).toBe(false)
    expect(api.create).not.toHaveBeenCalled()
  })
})
