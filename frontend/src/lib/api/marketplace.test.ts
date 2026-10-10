import { afterEach, describe, expect, it, vi } from 'vitest'
import { generateRecommendations, listDemoWorkers, MarketplaceApiError } from './marketplace'
import { recommendationApi, searchAgain } from '../../marketplace/recommendationActions'

const WORKER = {
  id: '7c0f3a52-6d1e-5b8a-9c4d-2e1f0a9b8c7d',
  name: 'Arjun Rao',
  zone_id: 'koramangala',
  service_radius_km: 8,
  category_id: 'electrical',
  years_experience: 9,
  price: 450,
  bio: 'Demo profile (fictional development data). Rewiring.',
  verification_status: 'verified',
  availability: 'available',
  skills: ['electrical_wiring'],
}

function stubFetch(status: number, body: unknown) {
  const fetch = vi.fn(async () => new Response(JSON.stringify(body), { status }))
  vi.stubGlobal('fetch', fetch)
  return fetch
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('listDemoWorkers', () => {
  it('GETs the development endpoint and maps public profiles', async () => {
    const fetch = stubFetch(200, { count: 1, workers: [WORKER] })

    const workers = await listDemoWorkers()

    expect(fetch).toHaveBeenCalledTimes(1)
    expect(fetch.mock.calls[0]).toEqual(['/api/marketplace/dev/demo-workers', expect.objectContaining({ method: 'GET' })])
    expect(workers).toEqual([
      {
        id: WORKER.id,
        name: 'Arjun Rao',
        zoneId: 'koramangala',
        serviceRadiusKm: 8,
        categoryId: 'electrical',
        yearsExperience: 9,
        price: 450,
        bio: WORKER.bio,
        verificationStatus: 'verified',
        availability: 'available',
        skills: ['electrical_wiring'],
      },
    ])
  })

  it('never carries fields outside the public profile', async () => {
    stubFetch(200, { count: 1, workers: [{ ...WORKER, phone: '0000000001', score: 0.9 }] })

    const [worker] = await listDemoWorkers()

    expect(Object.keys(worker).sort()).toEqual(
      ['availability', 'bio', 'categoryId', 'id', 'name', 'price', 'serviceRadiusKm', 'skills', 'verificationStatus', 'yearsExperience', 'zoneId'].sort(),
    )
  })

  it('returns an empty list before the database is seeded', async () => {
    stubFetch(200, { count: 0, workers: [] })
    await expect(listDemoWorkers()).resolves.toEqual([])
  })

  it('rejects a malformed response instead of filling in defaults', async () => {
    stubFetch(200, { count: 1, workers: [{ ...WORKER, availability: 'sometimes' }] })
    await expect(listDemoWorkers()).rejects.toBeInstanceOf(MarketplaceApiError)
  })
})

describe('generateRecommendations', () => {
  const REQUEST_ID = '0f0e0d0c-0b0a-4908-8706-050403020100'
  const REQUEST = {
    id: REQUEST_ID, customer_id: 'a1b2c3d4-e5f6-4789-8abc-def012345678', description: 'Ceiling fan sparks', category_id: 'electrical',
    zone_id: 'koramangala', budget: 500, urgency: null, status: 'OPEN', requested_worker_id: null, created_at: '2026-10-10T10:00:00+00:00',
    requested_at: null, accepted_at: null, completed_at: null, cancelled_at: null,
  }
  const SET = { id: 'bbbbbbbb-0000-4000-8000-000000000002', model_version: 'stub', generated_at: '2026-10-10T10:00:00+00:00', candidate_count: 1 }
  const EMPTY_SET = { id: 'aaaaaaaa-0000-4000-8000-000000000001', model_version: 'stub', generated_at: '2026-10-10T09:00:00+00:00', candidate_count: 0 }

  async function failure(promise: Promise<unknown>): Promise<MarketplaceApiError> {
    try {
      await promise
    } catch (error) {
      expect(error).toBeInstanceOf(MarketplaceApiError)
      return error as MarketplaceApiError
    }
    throw new Error('expected a MarketplaceApiError')
  }

  it('POSTs an empty JSON object and maps a valid 201', async () => {
    const fetch = stubFetch(201, { request: REQUEST, recommendation_set: SET, workers: [{ rank: 1, worker: WORKER }] })

    const result = await generateRecommendations(REQUEST_ID)

    expect(fetch.mock.calls[0]).toEqual([
      `/api/marketplace/service-requests/${REQUEST_ID}/recommendations`,
      expect.objectContaining({ method: 'POST', body: '{}', headers: { 'Content-Type': 'application/json' } }),
    ])
    expect(result.recommendationSet.id).toBe(SET.id)
  })

  it('keeps the 201 status when the body fails validation', async () => {
    stubFetch(201, { request: REQUEST, recommendation_set: SET, workers: 'oops' })
    const error = await failure(generateRecommendations(REQUEST_ID))
    expect(error.status).toBe(201)
    expect(error.code).toBeNull()
  })

  it('keeps the 201 status when the body is not JSON', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response('<html>gateway</html>', { status: 201 })))
    expect((await failure(generateRecommendations(REQUEST_ID))).status).toBe(201)
  })

  it('keeps the 201 status when the body cannot be read', async () => {
    const broken = () => new ReadableStream({ start(controller) { controller.error(new Error('connection reset')) } })
    vi.stubGlobal('fetch', vi.fn(async () => new Response(broken(), { status: 201 })))
    expect((await failure(generateRecommendations(REQUEST_ID))).status).toBe(201)
  })

  it('reports definite failures with their status, and an unreachable backend as null', async () => {
    stubFetch(503, { error: 'recommender_unavailable', message: 'The recommendation system is not ready.' })
    const unavailable = await failure(generateRecommendations(REQUEST_ID))
    expect([unavailable.status, unavailable.code]).toEqual([503, 'recommender_unavailable'])

    vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('Failed to fetch') }))
    expect((await failure(generateRecommendations(REQUEST_ID))).status).toBeNull()
  })

  it('Search again over the real client: an invalid 201 is an uncertain outcome, never a connectivity failure', async () => {
    const fetch = stubFetch(201, { request: REQUEST, recommendation_set: SET, workers: 'oops' })
    const shown = {
      request: { id: REQUEST_ID } as never,
      recommendationSet: { id: EMPTY_SET.id, modelVersion: 'stub', generatedAt: EMPTY_SET.generated_at, candidateCount: 0 },
      workers: [],
    }

    const outcome = await searchAgain(recommendationApi, shown, new AbortController().signal)

    expect(outcome).toMatchObject({ kind: 'failed', uncertain: true })
    expect(outcome.kind === 'failed' && outcome.message).toMatch(/may have saved a new result.*Refresh status/)
    expect(fetch).toHaveBeenCalledTimes(1)
    expect(fetch.mock.calls[0]).toEqual([expect.stringMatching(/\/recommendations$/), expect.objectContaining({ method: 'POST' })])
  })
})
