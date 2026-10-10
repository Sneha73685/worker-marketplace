import { describe, expect, it, vi } from 'vitest'
import { MarketplaceApiError } from '../lib/api'
import type { MarketplaceRecommendations, MarketplaceServiceRequest, PublicWorkerProfile, ServiceRequestStatus } from '../lib/types'
import { canSearchAgain, loadStoredSet, resultAfterSearch, searchAgain } from './recommendationActions'
import type { RecommendationApi } from './recommendationActions'

const REQUEST_ID = '0f0e0d0c-0b0a-4908-8706-050403020100'
const EMPTY_SET = 'aaaaaaaa-0000-4000-8000-000000000001'
const NEW_SET = 'bbbbbbbb-0000-4000-8000-000000000002'

function request(status: ServiceRequestStatus = 'OPEN'): MarketplaceServiceRequest {
  return {
    id: REQUEST_ID,
    customerId: 'a1b2c3d4-e5f6-4789-8abc-def012345678',
    description: 'Ceiling fan sparks',
    categoryId: 'electrical',
    zoneId: 'koramangala',
    budget: 500,
    urgency: null,
    status,
    requestedWorkerId: null,
    createdAt: '2026-10-10T10:00:00+00:00',
    requestedAt: null,
    acceptedAt: null,
    completedAt: null,
    cancelledAt: null,
  }
}

const WORKER: PublicWorkerProfile = {
  id: '7c0f3a52-6d1e-4b8a-9c4d-2e1f0a9b8c7d',
  name: 'Arjun Rao',
  zoneId: 'koramangala',
  serviceRadiusKm: 8,
  categoryId: 'electrical',
  yearsExperience: 9,
  price: 450,
  bio: null,
  verificationStatus: 'verified',
  availability: 'available',
  skills: [],
}

function recs(setId: string, workers: PublicWorkerProfile[] = [], status: ServiceRequestStatus = 'OPEN'): MarketplaceRecommendations {
  return {
    request: request(status),
    recommendationSet: { id: setId, modelVersion: 'stub', generatedAt: '2026-10-10T10:00:00+00:00', candidateCount: workers.length },
    workers: workers.map((worker, i) => ({ rank: i + 1, worker })),
  }
}

function stubApi({ generate, getLatest }: Partial<Record<keyof RecommendationApi, () => Promise<MarketplaceRecommendations>>> = {}) {
  return {
    generate: vi.fn(generate ?? (async () => { throw new Error('generate not expected') })),
    getLatest: vi.fn(getLatest ?? (async () => { throw new Error('getLatest not expected') })),
  }
}

const signal = () => new AbortController().signal
const EMPTY = recs(EMPTY_SET)

describe('canSearchAgain', () => {
  it('is offered for an empty result of an OPEN request', () => {
    expect(canSearchAgain(request('OPEN'), EMPTY)).toBe(true)
  })

  it('is not offered when the result has workers', () => {
    expect(canSearchAgain(request('OPEN'), recs(EMPTY_SET, [WORKER]))).toBe(false)
  })

  it.each(['REQUESTED', 'ACCEPTED', 'COMPLETED', 'CANCELLED'] as const)('is not offered for a %s request', (status) => {
    expect(canSearchAgain(request(status), recs(EMPTY_SET, [], status))).toBe(false)
  })

  it('is not offered without a shown result, or for another request’s result', () => {
    expect(canSearchAgain(request('OPEN'), null)).toBe(false)
    const other = { ...EMPTY, request: { ...EMPTY.request, id: 'ffffffff-0000-4000-8000-000000000009' } }
    expect(canSearchAgain(request('OPEN'), other)).toBe(false)
  })
})

describe('searchAgain', () => {
  it('POSTs once and returns a new set, which replaces the shown result', async () => {
    const fresh = recs(NEW_SET, [WORKER])
    const api = stubApi({ generate: async () => fresh })

    const outcome = await searchAgain(api, EMPTY, signal())

    expect(outcome).toEqual({ kind: 'searched', data: fresh })
    expect(api.generate).toHaveBeenCalledTimes(1)
    expect(api.generate).toHaveBeenCalledWith(REQUEST_ID, expect.any(AbortSignal))
    expect(api.getLatest).not.toHaveBeenCalled()
    expect(resultAfterSearch(EMPTY, EMPTY, outcome)).toBe(fresh)
  })

  it('accepts a new set that is still empty (a genuine new search)', async () => {
    const stillEmpty = recs(NEW_SET)
    const outcome = await searchAgain(stubApi({ generate: async () => stillEmpty }), EMPTY, signal())
    expect(outcome).toEqual({ kind: 'searched', data: stillEmpty })
  })

  it('treats a response naming the shown set as a failure and keeps the old result', async () => {
    const api = stubApi({ generate: async () => recs(EMPTY_SET, [WORKER]) })

    const outcome = await searchAgain(api, EMPTY, signal())

    expect(outcome.kind).toBe('failed')
    expect(outcome.kind === 'failed' && outcome.message).toMatch(/didn’t return a new search.*still shown/)
    expect(resultAfterSearch(EMPTY, EMPTY, outcome)).toBe(EMPTY)
  })

  it('keeps the old result and reports a network failure — with no GET fallback', async () => {
    const api = stubApi({
      generate: async () => { throw new MarketplaceApiError('unreachable', null, null) },
      getLatest: async () => EMPTY,
    })

    const outcome = await searchAgain(api, EMPTY, signal())

    expect(outcome.kind).toBe('failed')
    expect(outcome.kind === 'failed' && outcome.message).toMatch(/couldn’t reach the marketplace.*still shown/)
    expect(api.getLatest).not.toHaveBeenCalled()
    expect(resultAfterSearch(EMPTY, EMPTY, outcome)).toBe(EMPTY)
  })

  it('keeps the old result and reports a backend error', async () => {
    const api = stubApi({ generate: async () => { throw new MarketplaceApiError('The recommendation system is not ready.', 503, 'recommender_unavailable') } })

    const outcome = await searchAgain(api, EMPTY, signal())

    expect(outcome).toEqual({ kind: 'failed', uncertain: false, code: 'recommender_unavailable', message: expect.stringMatching(/isn’t ready.*still shown/) })
    expect(api.getLatest).not.toHaveBeenCalled()
  })

  it('reports a request that is no longer open with its code (the page then re-reads it)', async () => {
    const api = stubApi({ generate: async () => { throw new MarketplaceApiError('only an OPEN request…', 409, 'request_not_open') } })
    const outcome = await searchAgain(api, EMPTY, signal())
    expect(outcome).toEqual({ kind: 'failed', uncertain: false, code: 'request_not_open', message: expect.stringMatching(/no longer open/) })
  })

  it('reports a success response it could not read as an uncertain outcome — not a network failure, no retry', async () => {
    // What generateRecommendations throws for a 201 whose body is invalid or unreadable.
    const api = stubApi({
      generate: async () => { throw new MarketplaceApiError('…returned an unexpected shape…', 201, null) },
      getLatest: async () => recs(NEW_SET, [WORKER]),
    })

    const outcome = await searchAgain(api, EMPTY, signal())

    expect(outcome).toEqual({ kind: 'failed', uncertain: true, code: null, message: expect.stringMatching(/may have saved a new result.*still shown.*Refresh status/) })
    expect(outcome.kind === 'failed' && outcome.message).not.toMatch(/couldn’t reach|connection/)
    expect(api.generate).toHaveBeenCalledTimes(1)
    expect(api.getLatest).not.toHaveBeenCalled()
    expect(resultAfterSearch(EMPTY, EMPTY, outcome)).toBe(EMPTY)
  })

  it('keeps definite HTTP failures definite (a 5xx is not uncertain)', async () => {
    const api = stubApi({ generate: async () => { throw new MarketplaceApiError('an unexpected server error occurred', 500, 'internal_error') } })
    const outcome = await searchAgain(api, EMPTY, signal())
    expect(outcome).toEqual({ kind: 'failed', uncertain: false, code: 'internal_error', message: 'an unexpected server error occurred. Your earlier result is still shown. Try Search again.' })
  })

  it('after an uncertain outcome, Refresh GETs the latest stored set (the new one) without POSTing', async () => {
    const saved = recs(NEW_SET, [WORKER])
    const api = stubApi({
      generate: async () => { throw new MarketplaceApiError('unreadable', 201, null) },
      getLatest: async () => saved,
    })
    const outcome = await searchAgain(api, EMPTY, signal())
    expect(outcome.kind === 'failed' && outcome.uncertain).toBe(true)

    const loaded = await loadStoredSet(api, REQUEST_ID, true, signal())

    expect(loaded).toEqual({ data: saved, generated: false })
    expect(api.generate).toHaveBeenCalledTimes(1)
    expect(api.getLatest).toHaveBeenCalledTimes(1)
  })

  it('rethrows when aborted, so nothing is applied', async () => {
    const controller = new AbortController()
    const api = stubApi({ generate: async () => { controller.abort(); throw new DOMException('aborted', 'AbortError') } })
    await expect(searchAgain(api, EMPTY, controller.signal)).rejects.toThrow('aborted')
  })

  it('never replaces a result other than the one it searched for', () => {
    const outcome = { kind: 'searched', data: recs(NEW_SET, [WORKER]) } as const
    const other = recs('cccccccc-0000-4000-8000-000000000003')
    expect(resultAfterSearch(other, EMPTY, outcome)).toBe(other)
  })
})

describe('loadStoredSet (Refresh)', () => {
  it('GETs the stored set and never POSTs when one exists — even an empty one', async () => {
    const api = stubApi({ getLatest: async () => EMPTY })

    const loaded = await loadStoredSet(api, REQUEST_ID, true, signal())

    expect(loaded).toEqual({ data: EMPTY, generated: false })
    expect(api.getLatest).toHaveBeenCalledTimes(1)
    expect(api.generate).not.toHaveBeenCalled()
  })

  it('generates only when no set was ever stored for an OPEN request', async () => {
    const fresh = recs(NEW_SET, [WORKER])
    const api = stubApi({
      getLatest: async () => { throw new MarketplaceApiError('none', 404, 'recommendation_not_found') },
      generate: async () => fresh,
    })
    expect(await loadStoredSet(api, REQUEST_ID, true, signal())).toEqual({ data: fresh, generated: true })
    expect(api.generate).toHaveBeenCalledTimes(1)
  })

  it('does not rank a closed request that has no stored set', async () => {
    const api = stubApi({ getLatest: async () => { throw new MarketplaceApiError('none', 404, 'recommendation_not_found') } })
    expect(await loadStoredSet(api, REQUEST_ID, false, signal())).toBeNull()
    expect(api.generate).not.toHaveBeenCalled()
  })

  it('surfaces other read failures without POSTing', async () => {
    const api = stubApi({ getLatest: async () => { throw new MarketplaceApiError('boom', 500, 'internal_error') } })
    await expect(loadStoredSet(api, REQUEST_ID, true, signal())).rejects.toThrow('boom')
    expect(api.generate).not.toHaveBeenCalled()
  })
})
