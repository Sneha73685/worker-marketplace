import { afterEach, describe, expect, it, vi } from 'vitest'
import { listDemoWorkers, MarketplaceApiError } from './marketplace'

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
